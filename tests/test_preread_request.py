"""A pre-read IR is adopted only when it equals the pipeline's own read (#1274).

The gateway reads a request into IR to route it, then the pipeline reads it
again.  ``PreReadRequest.fits`` lets the pipeline adopt the first read.  Each
test compares the adopted path with a fresh read of an equal body, so the
adoption can never be visible in the converted request.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from llm_rosetta import ConversionPipeline
from llm_rosetta.pipeline.chat.preread import PreReadRequest, preread_request

_MESSAGES = {
    "model": "m",
    "max_tokens": 64,
    "system": [{"type": "text", "text": "be brief"}],
    "messages": [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "ls", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "x"}],
        },
    ],
    "tools": [{"name": "ls", "description": "d", "input_schema": {"type": "object"}}],
}
_CHAT = {
    "model": "m",
    "messages": [{"role": "user", "content": "hi"}],
}


def assert_ctx(context: Any) -> Any:
    assert context is not None
    return context


_RESPONSES = {"model": "m", "input": "hi"}


def _convert(
    source: str,
    target: str,
    body: dict[str, Any],
    pre: PreReadRequest | None,
    *,
    session_key: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    pipe = ConversionPipeline(
        source,
        target,
        upstream_model=str(body.get("model")),
        log_warnings=False,
        session_key=session_key,
    )
    ir = pipe.read_request(body, preread=pre)
    return ir, pipe.write_request(ir), pipe.preread_adopted


@pytest.mark.parametrize("target", ["chat_completions", "messages", "open_responses"])
def test_a_clean_unchanged_request_is_adopted_and_converts_identically(target):
    body = copy.deepcopy(_MESSAGES)
    pre = preread_request("messages", body)
    assert pre is not None and pre.reusable

    _, adopted_out, adopted = _convert("messages", target, body, pre)
    _, fresh_out, fresh = _convert("messages", target, copy.deepcopy(_MESSAGES), None)

    assert adopted is True and fresh is False
    assert adopted_out == fresh_out


def test_a_rewritten_model_is_read_again():
    # The gateway sets ``body["model"]`` to the upstream name after routing.
    body = copy.deepcopy(_MESSAGES)
    pre = preread_request("messages", body)
    assert pre is not None
    body["model"] = "upstream-name"

    ir, out, adopted = _convert("messages", "chat_completions", body, pre)
    fresh_body = copy.deepcopy(_MESSAGES)
    fresh_body["model"] = "upstream-name"
    fresh_ir, fresh_out, _ = _convert("messages", "chat_completions", fresh_body, None)

    assert adopted is False
    assert ir == fresh_ir and out == fresh_out


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.__setitem__("temperature", 0.1),
        lambda b: b.__setitem__("messages", list(b["messages"])),
        lambda b: b.pop("tools"),
    ],
    ids=["added key", "replaced list", "removed key"],
)
def test_a_changed_top_level_is_read_again(mutate):
    body = copy.deepcopy(_MESSAGES)
    pre = preread_request("messages", body)
    assert pre is not None
    mutate(body)

    ir, out, adopted = _convert("messages", "chat_completions", body, pre)
    fresh_ir, fresh_out, _ = _convert(
        "messages", "chat_completions", copy.deepcopy(body), None
    )

    assert adopted is False
    assert ir == fresh_ir and out == fresh_out


def test_another_body_object_is_read_again():
    pre = preread_request("messages", copy.deepcopy(_MESSAGES))
    assert pre is not None

    _, _, adopted = _convert(
        "messages", "chat_completions", copy.deepcopy(_MESSAGES), pre
    )

    assert adopted is False


def test_a_pre_read_is_adopted_once():
    body = copy.deepcopy(_MESSAGES)
    pre = preread_request("messages", body)
    assert pre is not None

    assert _convert("messages", "chat_completions", body, pre)[2] is True
    # The first pipeline changed the IR (metadata injection); a retry must not see it.
    assert _convert("messages", "chat_completions", body, pre)[2] is False


def test_a_different_session_key_is_read_again():
    body = copy.deepcopy(_MESSAGES)
    pre = preread_request("messages", body, session_key="a")
    assert pre is not None

    assert (
        _convert("messages", "chat_completions", body, pre, session_key="b")[2] is False
    )
    assert (
        _convert("messages", "chat_completions", body, pre, session_key="a")[2] is True
    )


def test_a_different_source_dialect_is_read_again():
    body = copy.deepcopy(_CHAT)
    pre = preread_request("chat_completions", body)
    assert pre is not None

    _, _, adopted = _convert("open_responses", "chat_completions", body, pre)

    assert adopted is False


def test_a_converter_option_the_pipeline_sets_blocks_adoption():
    # The Responses reader consults ``metadata_mode`` and ``lower_client_tool_search``,
    # which the pipeline always sets: the first read cannot know them.
    body = copy.deepcopy(_RESPONSES)
    pre = preread_request("open_responses", body)
    assert pre is not None
    assert {"metadata_mode", "lower_client_tool_search"} <= set(pre._seen)

    ir, out, adopted = _convert("open_responses", "chat_completions", body, pre)
    fresh_ir, fresh_out, _ = _convert(
        "open_responses", "chat_completions", copy.deepcopy(_RESPONSES), None
    )

    assert adopted is False
    assert ir == fresh_ir and out == fresh_out


def test_a_read_that_warns_is_not_reusable(monkeypatch):
    # A loss recorded during the read belongs to the pipeline's own context
    # (its provenance names the target), so such a read must run there.
    import llm_rosetta

    real = llm_rosetta.get_converter_for_provider("messages")

    class Warns:
        def request_from_provider(self, body, context=None, **kw):
            assert_ctx(context).warnings.append("something was dropped")
            return real.request_from_provider(body, context=context, **kw)

    monkeypatch.setattr(llm_rosetta, "get_converter_for_provider", lambda _p: Warns())

    pre = preread_request("messages", copy.deepcopy(_MESSAGES))

    assert pre is not None and not pre.reusable


def test_a_read_that_iterates_the_options_is_not_reusable(monkeypatch):
    import llm_rosetta

    real = llm_rosetta.get_converter_for_provider("messages")

    class Peeks:
        def request_from_provider(self, body, context=None, **kw):
            dict(assert_ctx(context).options)
            return real.request_from_provider(body, context=context, **kw)

    monkeypatch.setattr(llm_rosetta, "get_converter_for_provider", lambda _p: Peeks())

    pre = preread_request("messages", copy.deepcopy(_MESSAGES))

    assert pre is not None and not pre.reusable


def test_a_read_that_writes_the_options_is_not_reusable(monkeypatch):
    import llm_rosetta

    real = llm_rosetta.get_converter_for_provider("messages")

    class Writes:
        def request_from_provider(self, body, context=None, **kw):
            assert_ctx(context).options["x"] = 1
            return real.request_from_provider(body, context=context, **kw)

    monkeypatch.setattr(llm_rosetta, "get_converter_for_provider", lambda _p: Writes())

    pre = preread_request("messages", copy.deepcopy(_MESSAGES))

    assert pre is not None and not pre.reusable


def test_an_unconvertible_body_gives_no_pre_read():
    body = {"model": "m", "messages": [{"role": "weird", "content": "x"}]}

    assert preread_request("messages", body) is None


def test_a_source_pre_ir_transform_blocks_adoption(monkeypatch):
    body = copy.deepcopy(_MESSAGES)
    pre = preread_request("messages", body)
    assert pre is not None
    pipe = ConversionPipeline(
        "messages", "chat_completions", upstream_model="m", log_warnings=False
    )
    monkeypatch.setattr(pipe, "_source_pre_ir_transforms", [lambda b: b])

    pipe.read_request(body, preread=pre)

    assert pipe.preread_adopted is False
