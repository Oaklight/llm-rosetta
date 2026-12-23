"""A Messages URL with mixed upstream envelopes, through two HTTP sockets."""

import json

import pytest

from llm_rosetta.contracts.shim import ProviderShim
from llm_rosetta.contracts.transform import strip_fields
from llm_rosetta.shims import register_shim, unregister_shim

from .batch_harness import raw_config, serve, start_batch_upstream

SHIM = "mixed--messages"
REQUEST = {
    "model": "alias",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 20,
}
MESSAGE = {
    "type": "message",
    "role": "assistant",
    "id": "msg_a",
    "model": "real",
    "content": [{"type": "text", "text": "Hello"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 2, "output_tokens": 1},
}
CHAT = {
    "object": "chat.completion",
    "id": "chatcmpl-a",
    "model": "real",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello"},
            "finish_reason": "stop",
        }
    ],
}


@pytest.fixture(autouse=True)
def shim():
    register_shim(
        ProviderShim(name=SHIM, format="messages", accepts_chat_response=True)
    )
    yield
    unregister_shim(SHIM)


def _config(url):
    return raw_config(
        (
            "mixed",
            {"type": SHIM, "base_url": url + "/server/anthropic", "api_key": "dummy"},
        ),
        models={"alias": {"provider": "mixed", "upstream_model": "real"}},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/messages", "/v1/messages"])
@pytest.mark.parametrize("reply", [CHAT, MESSAGE, {"choices": []}, {}])
async def test_json(path, reply):
    def answer(fake, net, method, upstream_path):
        net.json(200, reply)
        return True

    with start_batch_upstream(answer) as (fake, url):
        async with serve(_config(url)) as gateway:
            status, _, body = await gateway.json_request("POST", path, REQUEST)
        assert fake.requests[-1].path == "/server/anthropic/v1/messages"
        assert json.loads(fake.requests[-1].body)["max_tokens"] == 20
    if reply in (CHAT, MESSAGE):
        assert (status, body["type"], body["stop_reason"]) == (
            200,
            "message",
            "end_turn",
        )
        assert [(block["type"], block["text"]) for block in body["content"]] == [
            ("text", "Hello")
        ]
    else:
        assert (status, body["type"]) == (502, "error")


def _events(chat):
    if chat:
        return [
            dict(
                id="chatcmpl-a",
                model="real",
                choices=[{"index": 0, "delta": delta, "finish_reason": finish}],
            )
            for delta, finish in [
                ({"role": "assistant", "content": "Hello"}, None),
                ({}, "stop"),
            ]
        ]
    return [
        {
            "type": "message_start",
            "message": dict(MESSAGE, content=[], stop_reason=None),
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hello"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 1},
        },
        {"type": "message_stop"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/messages", "/v1/messages"])
async def test_missing_messages_is_refused_before_upstream(path):
    with start_batch_upstream() as (fake, url):
        async with serve(_config(url)) as gateway:
            status, _, body = await gateway.json_request(
                "POST", path, {"model": "alias"}
            )
        assert status == 400 and body["type"] == "error"
        assert "messages" in body["error"]["message"]
        assert not fake.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/messages", "/messages/count_tokens"])
async def test_alias_requires_the_same_gateway_credentials(path):
    config = _config("http://127.0.0.1:1")
    config["server"]["open_on_no_keys"] = False
    async with serve(config) as gateway:
        status, _, body = await gateway.json_request("POST", path, REQUEST)
    assert status == 403 and body["type"] == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/messages", "/v1/messages"])
@pytest.mark.parametrize("chat", [True, False])
@pytest.mark.parametrize("ending", ["truncated", "error", "complete"])
async def test_stream(path, chat, ending):
    def answer(fake, net, method, upstream_path):
        events = _events(chat)
        if ending != "complete":
            events.pop()
        if ending == "error":
            events.append(
                {
                    "type": "error",
                    "error": {"type": "api_error", "message": "fixture refusal"},
                }
            )
        chunks = []
        for ev in events:
            prefix = "" if chat else f"event: {ev['type']}\n"
            chunks.append(f"{prefix}data: {json.dumps(ev)}\n\n")
        if chat and ending == "complete":
            chunks.append("data: [DONE]\n\n")
        net.raw(200, "".join(chunks).encode(), "text/event-stream")
        return True

    with start_batch_upstream(answer) as (fake, url):
        async with serve(_config(url)) as gateway:
            status, headers, payload = await gateway.request(
                "POST",
                path,
                body=json.dumps(dict(REQUEST, stream=True)).encode(),
                content_type="application/json",
            )
        assert fake.requests[-1].path == "/server/anthropic/v1/messages"
        assert json.loads(fake.requests[-1].body)["stream"] is True
    assert status == 200 and "text/event-stream" in headers["content-type"]
    events = [
        json.loads(line[5:])
        for line in payload.splitlines()
        if line.startswith(b"data:")
    ]
    kinds = [ev["type"] for ev in events]
    if ending != "complete":
        assert kinds[-1] == "error"
        assert kinds.count("error") == 1
        assert "message_stop" not in kinds
    else:
        assert kinds.count("message_start") == kinds.count("message_stop") == 1
        assert kinds[-1] == "message_stop"
        assert [
            ev["delta"]["text"] for ev in events if ev["type"] == "content_block_delta"
        ] == ["Hello"]


def test_chat_envelope_survives_messages_only_transforms():
    """Detection uses the reply dialect, not fields removed by Messages transforms."""
    from llm_rosetta.pipeline import ConversionPipeline

    name = "mixed-transform--messages"
    register_shim(
        ProviderShim(
            name=name,
            format="messages",
            accepts_chat_response=True,
            response_body_transforms=(strip_fields("choices"),),
            pre_ir_transforms=(strip_fields("stop_reason"),),
        )
    )
    try:
        pipeline = ConversionPipeline("messages", name)
        pipeline.convert_request(REQUEST)
        body = pipeline.convert_response(CHAT)
        assert body["content"][0]["text"] == "Hello"

        processor = pipeline.create_stream_processor()
        events = []
        for chunk in _events(chat=True):
            events.extend(processor.process_chunk(chunk))
        events.extend(processor.process_chunk(None))
        assert any(
            event.get("type") == "content_block_delta"
            and event.get("delta", {}).get("text") == "Hello"
            for event in events
        )
    finally:
        unregister_shim(name)


def test_native_messages_transforms_keep_their_existing_meaning():
    """A legal Messages transform still applies once to a native reply."""
    from llm_rosetta.pipeline import ConversionPipeline

    name = "mixed-native-transform--messages"
    register_shim(
        ProviderShim(
            name=name,
            format="messages",
            accepts_chat_response=True,
            response_body_transforms=(strip_fields("stop_sequence"),),
        )
    )
    try:
        pipeline = ConversionPipeline("messages", name)
        pipeline.convert_request(REQUEST)
        reply = dict(MESSAGE, stop_sequence="hidden")
        body = pipeline.convert_response(reply)
        assert body["content"][0]["text"] == "Hello"
        assert body["stop_reason"] == "end_turn"
        assert body["stop_sequence"] is None
    finally:
        unregister_shim(name)
