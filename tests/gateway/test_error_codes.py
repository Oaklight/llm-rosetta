"""The error-code module owns the status table, the catalogue and body rules.

The refactor moved four set literals and three body matchers out of the proxy,
the middleware and the transport.  These tests hold the moved table to exactly
the statuses the gateway classified before the move, hold every exclusion to a
written reason, and hold the catalogue to the data rule: a row exists only
because a capture was taken.
"""

from __future__ import annotations

import json
import re

import pytest

from llm_rosetta.api import ErrorClassRule

from llm_rosetta_gateway.error_codes import catalogue, classes, matching


class TestStatusTable:
    def test_the_table_covers_exactly_the_statuses_the_gateway_classified(self):
        """The four sets are the ones the proxy carried before the move."""
        assert classes.TRANSIENT_STATUSES == frozenset(
            {408, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}
        )
        assert classes.CAPACITY_STATUSES == frozenset(
            {503, 529, 520, 521, 522, 523, 524}
        )
        assert classes.REFUSAL_STATUSES == frozenset({402, 429})
        assert classes.BODY_REJECTION_STATUSES == frozenset({400, 422})

    def test_a_status_is_listed_once_and_carries_a_reason(self):
        statuses = [rule.status for rule in classes.STATUS_RULES]
        assert len(statuses) == len(set(statuses)), "a status is listed twice"
        for rule in classes.STATUS_RULES:
            assert rule.reason, f"status {rule.status} has no written reason"

    def test_the_table_is_in_status_order(self):
        statuses = [rule.status for rule in classes.STATUS_RULES]
        assert statuses == sorted(statuses)

    def test_only_a_transient_status_can_count_as_capacity(self):
        for rule in classes.STATUS_RULES:
            if rule.capacity:
                assert rule.error_class is classes.ErrorClass.TRANSIENT, rule.status

    @pytest.mark.parametrize("status", (501, 505, 506, 507, 510, 511))
    def test_a_deliberate_exclusion_stays_unknown_with_its_reason(self, status):
        """These describe a misconfigured endpoint, not a provider out of capacity."""
        rule = classes.status_rule(status)
        assert rule.error_class is classes.ErrorClass.UNKNOWN
        assert "configuration fault" in rule.reason

    def test_the_401_auth_path_owns_its_status(self):
        """A table class for 401 would route around refresh and the policy answer."""
        rule = classes.status_rule(401)
        assert rule.error_class is classes.ErrorClass.UNKNOWN
        assert "401 auth path" in rule.reason

    def test_a_403_waits_for_a_body_rule(self):
        """#1951 classifies a 403 by its body; until then it passes through."""
        rule = classes.status_rule(403)
        assert rule.error_class is classes.ErrorClass.UNKNOWN
        assert "#1951" in rule.reason

    def test_an_unlisted_status_is_unknown_and_keeps_its_number(self):
        rule = classes.status_rule(418)
        assert rule.status == 418
        assert rule.error_class is classes.ErrorClass.UNKNOWN
        assert classes.error_class(418) is classes.ErrorClass.UNKNOWN

    def test_a_client_error_is_not_a_body_rejection_unless_listed(self):
        """Only 400/422 attach the tool hints; a 404 has nothing to attribute."""
        assert classes.error_class(404) is classes.ErrorClass.UNKNOWN
        assert classes.error_class(400) is classes.ErrorClass.REQUEST
        assert classes.error_class(422) is classes.ErrorClass.REQUEST


class TestCatalogue:
    def test_an_unlisted_code_is_unknown(self):
        assert catalogue.lookup("no_such_vendor", "no_such_code") is (
            classes.ErrorClass.UNKNOWN
        )
        assert catalogue.lookup("no_such_vendor", None) is classes.ErrorClass.UNKNOWN

    def test_a_row_is_keyed_once(self):
        keys = [(row.family, row.code) for row in catalogue.CATALOGUE]
        assert len(keys) == len(set(keys)), "a (family, code) row is listed twice"

    def test_every_row_carries_a_capture_date_and_raw_body(self):
        """The catalogue is data: a row without a capture is a guess."""
        for row in catalogue.CATALOGUE:
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", row.captured), row
            assert isinstance(row.body, str) and row.body.strip(), row
            assert catalogue.row(row.family, row.code) is row
            assert catalogue.lookup(row.family, row.code) is row.error_class


class TestExtractErrorCode:
    def test_openai_code(self):
        body = {
            "error": {
                "message": "quota",
                "type": "insufficient_quota",
                "code": "insufficient_quota",
            }
        }
        assert matching.extract_error_code(body) == "insufficient_quota"

    def test_anthropic_type(self):
        body = {"type": "error", "error": {"type": "permission_error", "message": "no"}}
        assert matching.extract_error_code(body) == "permission_error"

    def test_google_symbol_not_the_http_number(self):
        """Google's error.code is the status; error.status is the symbol."""
        body = {
            "error": {"code": 403, "message": "denied", "status": "PERMISSION_DENIED"}
        }
        assert matching.extract_error_code(body) == "PERMISSION_DENIED"

    def test_a_json_string_and_bytes_parse(self):
        text = json.dumps({"error": {"code": "rate_limit_exceeded"}})
        assert matching.extract_error_code(text) == "rate_limit_exceeded"
        assert matching.extract_error_code(text.encode()) == "rate_limit_exceeded"

    def test_no_code_is_none(self):
        assert matching.extract_error_code({"error": {"message": "no"}}) is None
        assert matching.extract_error_code("not json") is None
        assert matching.extract_error_code(["not", "a", "mapping"]) is None

    def test_an_integer_code_alone_is_skipped(self):
        assert matching.extract_error_code({"error": {"code": 429}}) is None


class TestBodyRules:
    def test_the_status_that_lets_a_body_decide_is_pinned(self):
        assert classes.BODY_DECIDED_STATUSES == frozenset({403})
        assert classes.status_rule(403).status in classes.BODY_DECIDED_STATUSES

    def test_every_body_rule_carries_its_capture(self):
        """A pattern without the measured body beside it would be a guess."""
        assert catalogue.BODY_RULES, "the 403 captures from #1951 are data"
        for entry in catalogue.BODY_RULES:
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", entry.captured), entry
            assert entry.rule.compiled.search(entry.sample), entry.rule.pattern
            assert entry.rule.error_class in ("credential", "request"), entry

    def test_a_matching_body_decides_a_403(self):
        sample = catalogue.BODY_RULES[0]
        matched = matching.match_error_class(403, sample.sample)
        assert matched is not None
        assert matched.error_class == sample.rule.error_class

    def test_a_body_decides_nothing_outside_the_body_decided_statuses(self):
        sample = catalogue.BODY_RULES[0]
        assert matching.match_error_class(400, sample.sample) is None
        assert matching.match_error_class(429, sample.sample) is None

    def test_a_shim_rule_is_tried_before_the_builtin_fallback(self):
        declared = ErrorClassRule(pattern=r"subscription", error_class="request")
        sample = catalogue.BODY_RULES[0].sample
        matched = matching.match_error_class(403, sample, (declared,))
        assert matched is declared

    def test_an_unlisted_body_is_undecided(self):
        assert matching.match_error_class(403, '{"error": {"message": "no"}}') is None

    def test_the_body_is_matched_in_its_serialized_form(self):
        """Regexes with escaped quotes must match a compact body too."""
        rule = next(
            entry
            for entry in catalogue.BODY_RULES
            if "USER_PROJECT_DENIED" in entry.rule.pattern
        )
        compact = json.dumps(json.loads(rule.sample), separators=(",", ":"))
        assert matching.match_error_class(403, compact) is rule.rule
